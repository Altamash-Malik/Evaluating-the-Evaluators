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


RUBRIC_GENERATION_PROMPT = """You are an expert AI evaluator of financial narratives for business communication.
Your task is to generate the COMPLETE EVALUATION PROMPT/RUBRICS to evaluate a financial narrative.

This prompt will be used to evaluate a story written by a specific creator type for a specific audience type.

CONTEXT:
- Creator Type: {{creator_type}}
- Audience Type: {{audience_type}}
- Source Data Available: {{has_source_data}}
- Known Creator Voice Preferences (ground your CREATOR VOICE ALIGNMENT criteria in these
  specific markers instead of inventing generic ones): {{creator_preferences}}

Generate a COMPLETE, detailed evaluation prompt that an expert evaluator would use to score the story on 4 dimensions:

1. DATA FIDELITY (1-5 scale) - Does the narration have correct numbers and facts?
2. NARRATIVE COHERENCE (1-5 scale) - Does the story make sense and flow well?
3. AUDIENCE APPROPRIATENESS (1-5 scale) - Is it written right for the reader?
4. CREATOR VOICE ALIGNMENT (1-5 scale) - Does it sound like the creator type?

The prompt should:
- Be specific to {{creator_type}} creators and {{audience_type}} audiences
- Include specific criteria and sub-checks for each dimension
- Provide clear scoring guidance (what makes a 1 vs 5)
- Include examples of what to look for
- Be detailed enough to guide evaluation

Return ONLY the complete evaluation prompt as a single text string (not JSON).
This prompt will be used directly to evaluate stories.
"""


def extract_source_data_from_row(row):
    source_data = ""

    for col in ["Pre Text", "Table Original", "Table Formatted", "Post Text"]:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            source_data += f"{str(row[col])}\n\n"

    return source_data if source_data else None


def safe_int(value):
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except:
            return None
    return None


def get_dimension_score(result, dimension_key):
    if not isinstance(result, dict):
        return None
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


def call_openrouter_text(model_name, prompt, api_key, max_retries=MAX_RETRIES):
    """Call OpenRouter and return the raw text response (used for Stage 1 rubric generation)."""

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

                return content.strip()

            elif response.status_code == 429:
                if attempt < max_retries - 1:
                    wait_time = RATE_LIMIT_WAIT + (BASE_WAIT_TIME * attempt)
                    print(f" Rate limited (429). Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f" Rate limited after {max_retries} attempts")
                    return None

            elif response.status_code in [502, 503]:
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


def call_openrouter_json(model_name, prompt, api_key, max_retries=MAX_RETRIES):
    """Call OpenRouter and parse a JSON object out of the response (used for Stage 2 evaluation)."""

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

            elif response.status_code in [502, 503]:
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


def generate_evaluation_prompt(row, model_name, api_key):
    """Stage 1: ask this juror model to generate the complete evaluation prompt/rubrics."""
    creator = str(row.get("Creator", "unknown")).capitalize()
    audience = str(row.get("Audience", "unknown")).capitalize()
    source_data = extract_source_data_from_row(row)
    has_source_data = "Yes" if source_data else "No"
    creator_preferences = json.dumps(get_creator_profile(row.get("Creator", "unknown"), row.get("Creator Type")))

    prompt = RUBRIC_GENERATION_PROMPT.replace("{{creator_type}}", creator)
    prompt = prompt.replace("{{audience_type}}", audience)
    prompt = prompt.replace("{{has_source_data}}", has_source_data)
    prompt = prompt.replace("{{creator_preferences}}", creator_preferences)

    return call_openrouter_text(model_name, prompt, api_key)


def evaluate_story_with_generated_prompt(row, generated_prompt, model_name, api_key):
    """Stage 2: use this juror model's own generated rubric to evaluate the story."""
    source_data = extract_source_data_from_row(row)
    narration = str(row.get("Narration", ""))

    context = source_data if source_data else "No source data"
    complete_prompt = f"""{generated_prompt}

SOURCE DATA (verify facts against this):
{context[:2000]}

STORY TO EVALUATE:
{narration[:1000]}

Return ONLY a JSON object with this structure:

{{
  "data_fidelity": {{
    "score": <1-5>,
    "justification": "<why this score>"
  }},
  "narrative_coherence": {{
    "score": <1-5>,
    "justification": "<why this score>"
  }},
  "audience_appropriateness": {{
    "score": <1-5>,
    "justification": "<why this score>"
  }},
  "creator_voice_alignment": {{
    "score": <1-5>,
    "justification": "<why this score>"
  }},
  "summary": {{
    "average_score": <1.0-5.0>,
    "verdict": "<PASS or FAIL>"
  }}
}}
"""

    return call_openrouter_json(model_name, complete_prompt, api_key)


def run_two_stage_for_model(row, model_key, api_key):
    """Runs Stage 1 (generate rubric) then Stage 2 (evaluate) for a single juror model."""
    model_name = MODELS[model_key]["name"]
    display = MODELS[model_key]["display"]

    print(f"\n{display}:")

    print(f"  [STAGE 1] Generating evaluation prompt...")
    generated_prompt = generate_evaluation_prompt(row, model_name, api_key)

    if not generated_prompt:
        print(f"  Failed to generate evaluation prompt")
        return None, None

    print(f"  Evaluation prompt generated ({len(generated_prompt)} chars)")
    time.sleep(2)

    print(f"  [STAGE 2] Evaluating story using generated prompt...")
    result = evaluate_story_with_generated_prompt(row, generated_prompt, model_name, api_key)
    print_model_scores(display, result)

    return generated_prompt, result


def main():
    if not OPENROUTER_API_KEY:
        print("ERROR: Add your OpenRouter API key to OPENROUTER_API_KEY in config.py")
        return

    print(f"\n{'='*100}")
    print(f"JURY EVALUATION - TWO STAGE PROCESS (3 FREE MODELS)")
    print(f"Stage 1: Each juror model generates its own evaluation prompt/rubrics")
    print(f"Stage 2: Each juror model evaluates the story using its own generated prompt")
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

        prompt_1, result_1 = run_two_stage_for_model(row, "model_1", OPENROUTER_API_KEY)
        time.sleep(5)

        prompt_2, result_2 = run_two_stage_for_model(row, "model_2", OPENROUTER_API_KEY)
        time.sleep(5)

        prompt_3, result_3 = run_two_stage_for_model(row, "model_3", OPENROUTER_API_KEY)

        print(f"\n{'='*100}\n")

        all_results.append({
            "question_num": idx,
            "id": record_id,
            "question": question,
            "source_data_chars": len(source_data) if source_data else 0,
            "creator_type": str(row.get("Creator", "unknown")).capitalize(),
            "audience_type": str(row.get("Audience", "unknown")).capitalize(),
            "models": {
                "model_1": {"generated_evaluation_prompt": prompt_1, "evaluation_result": result_1},
                "model_2": {"generated_evaluation_prompt": prompt_2, "evaluation_result": result_2},
                "model_3": {"generated_evaluation_prompt": prompt_3, "evaluation_result": result_3},
            }
        })

    output = {
        "timestamp": datetime.now().isoformat(),
        "process": "Two-Stage (Generate Prompt → Evaluate) — Jury of 3 models",
        "results": all_results
    }

    with open("results_prompt3_jurynew.json", 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to: results_prompt3_jurynew.json\n")


if __name__ == "__main__":
    main()
