import json
import sys
import time
import pandas as pd
import requests
from datetime import datetime

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


from config import (
    EXCEL_FILE_PATH,
    SHEET_NAME,
    OPENROUTER_API_KEY,
    JURY_MODELS as MODELS,
    MAX_RETRIES,
    BASE_WAIT_TIME,
    RATE_LIMIT_WAIT,
    get_creator_profile,
)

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

[CREATOR_PROFILE] — the profile of the intended author/voice:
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

def extract_source_data_from_row(row):
    source_data = ""
    
    for col in ["Pre Text", "Table Original", "Table Formatted", "Post Text"]:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            source_data += f"{str(row[col])}\n\n"
    
    return source_data if source_data else None


def get_dimension_score(result, dimension_key):
    dimension = result.get(dimension_key)
    if not isinstance(dimension, dict):
        return None
    return safe_int(dimension.get("score"))


def print_model_scores(label, result):
    if not result:
        print(f"  ERROR: No response from API")
        return None

    scores = {
        "D1 (Data Fidelity)": get_dimension_score(result, "data_fidelity"),
        "D2 (Narrative)": get_dimension_score(result, "narrative_coherence"),
        "D3 (Audience)": get_dimension_score(result, "audience_appropriateness"),
        "D4 (Creator Voice)": get_dimension_score(result, "creator_voice_alignment"),
    }

    if all(v is not None for v in scores.values()):
        avg = sum(scores.values()) / 4.0
        for name, value in scores.items():
            print(f"  {name}: {value}/5")
        print(f"  → TOTAL: {avg:.1f}/5")
    else:
        print(f"  ERROR: Could not parse scores from response")
        return None

    return scores


def safe_int(value):
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except:
            return None
    return None


def call_openrouter(model_name, prompt, api_key, max_retries=MAX_RETRIES):
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com",
        "X-Title": "FinQA Jury Evaluation"
    }
    
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16000,
        "temperature": 0.7,
        "reasoning": {"effort": "low"}
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=90)

            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"].get("content")

                if not content:
                    finish_reason = data["choices"][0].get("finish_reason")
                    print(f" Empty content (finish_reason={finish_reason}), retrying {attempt + 1}/{max_retries}...")
                    if attempt < max_retries - 1:
                        time.sleep(BASE_WAIT_TIME * (2 ** attempt))
                        continue
                    return None

                text = content.strip()

                start = text.find("{")
                end = text.rfind("}") + 1

                if start == -1 or end == 0:
                    return None

                json_text = text[start:end]
                try:
                    result = json.loads(json_text)
                    return result
                except json.JSONDecodeError:
                    return None

            elif response.status_code == 429: 
                if attempt < max_retries - 1:
                    wait_time = RATE_LIMIT_WAIT + (BASE_WAIT_TIME * attempt)
                    print(f" Rate limited (429). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f" Rate limited after {max_retries} attempts")
                    return None

            elif response.status_code in [502, 503]:  # Service unavailable
                if attempt < max_retries - 1:
                    wait_time = BASE_WAIT_TIME * (2 ** attempt)
                    print(f" Service error {response.status_code}. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f" Service error {response.status_code} after {max_retries} attempts")
                    return None
            else:
                print(f" HTTP error {response.status_code}")
                return None

        except Exception as e:
            print(f"Request error: {e}")
            if attempt < max_retries - 1:
                wait_time = BASE_WAIT_TIME * (2 ** attempt)
                time.sleep(wait_time)
                continue
            return None

    return None


def evaluate_with_model(row, model_name, api_key):


    source_data = extract_source_data_from_row(row)
    narration = str(row.get("Narration", ""))
    gold_answer = str(row.get("Gold Answer", "")) or "Not provided"
    creator_profile = json.dumps(get_creator_profile(row.get("Creator", "unknown"), row.get("Creator Type")))
    audience_profile = f"Audience: {row.get('Audience', 'unknown')}. Profile type: {row.get('Audience Type', 'unknown')}."

    context = source_data if source_data else "No source data provided"

    prompt = PROMPT_TEMPLATE.replace("{{JUROR_PERSONA}}", "an impartial, independent expert evaluator with no stake in the outcome")
    prompt = prompt.replace("{{SOURCE_DATA}}", context[:1500])
    prompt = prompt.replace("{{GOLD_ANSWER}}", gold_answer)
    prompt = prompt.replace("{{CREATOR_PROFILE}}", creator_profile)
    prompt = prompt.replace("{{AUDIENCE_PROFILE}}", audience_profile)
    prompt = prompt.replace("{{CANDIDATE_DATA_STORY}}", narration[:800])

    result = call_openrouter(model_name, prompt, api_key)

    return result


def main():
    if not OPENROUTER_API_KEY:
        print("ERROR: Add your OpenRouter API key to OPENROUTER_API_KEY in config.py")
        return
    
    print(f"\n{'='*100}")
    print(f"JURY EVALUATION - OPENROUTER (3 FREE MODELS)")
    print(f"{'='*100}\n")

    try:
        df = pd.read_excel(EXCEL_FILE_PATH, sheet_name=SHEET_NAME)
    except Exception as e:
        print(f"ERROR reading Excel: {str(e)}")
        return
    
    print(f"Loaded {len(df)} records\n")
    print(f"{'='*100}\n")
    
    all_results = []
    
    for idx, (row_idx, row) in enumerate(df.iterrows(), 1):
        record_id = str(row.get("ID", f"Record_{idx}"))
        question = str(row.get("Question", ""))
        source_data = extract_source_data_from_row(row)

        print(f"Question {idx}/{len(df)}")
        print(f"  ID: {record_id}")
        print(f"  Q: {question[:80]}..." if len(question) > 80 else f"  Q: {question}")
        
        if source_data:
            print(f"Source data found: {len(source_data)} chars")
        else:
            print(f"Source data: NOT FOUND")

        print(f"\nModel 1 ({MODELS['model_1']['display']}):")
        result_1 = evaluate_with_model(row, MODELS["model_1"]["name"], OPENROUTER_API_KEY)
        print_model_scores(MODELS["model_1"]["display"], result_1)
        time.sleep(5)

        print(f"\nModel 2 ({MODELS['model_2']['display']}):")
        result_2 = evaluate_with_model(row, MODELS["model_2"]["name"], OPENROUTER_API_KEY)
        print_model_scores(MODELS["model_2"]["display"], result_2)
        time.sleep(5)

        print(f"\nModel 3 ({MODELS['model_3']['display']}):")
        result_3 = evaluate_with_model(row, MODELS["model_3"]["name"], OPENROUTER_API_KEY)
        print_model_scores(MODELS["model_3"]["display"], result_3)

        print(f"\n{'='*100}\n")

        all_results.append({
            "question_num": idx,
            "id": record_id,
            "question": question,
            "source_data_chars": len(source_data) if source_data else 0,
            "models": {
                "model_1": result_1,
                "model_2": result_2,
                "model_3": result_3
            }
        })

    output = {
        "timestamp": datetime.now().isoformat(),
        "results": all_results
    }
    
    with open("results_prompt2_jury.json", 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Results saved to: results_prompt2_jury.json\n")


if __name__ == "__main__":
    main()