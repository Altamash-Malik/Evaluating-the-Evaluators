import json
import sys
import time
import pandas as pd
from openai import OpenAI
from datetime import datetime

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


from config import (
    EXCEL_FILE_PATH,
    SHEET_NAME,
    OPENROUTER_API_KEY as API_KEY,
    OPENROUTER_GEMINI_MODEL as MODEL_NAME,
    MAX_RETRIES,
    BASE_WAIT_TIME,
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


def call_gemini(prompt, client):
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}]
            )

            text = response.choices[0].message.content.strip()
            return text

        except Exception as e:
            if "429" in str(e):
                if attempt < MAX_RETRIES - 1:
                    print(f"Rate limited (429), retrying after 35s...")
                    time.sleep(35)
                    continue
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                if attempt < MAX_RETRIES - 1:
                    wait_time = BASE_WAIT_TIME * (2 ** attempt)
                    time.sleep(wait_time)
                    continue
            print(f"Gemini call failed: {str(e)[:200]}")
            return None

    return None


def call_gemini_json(prompt, client):
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}]
            )

            text = response.choices[0].message.content.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            
            if start == -1 or end == 0:
                return None
            
            json_text = text[start:end]
            result = json.loads(json_text)
            return result
        
        except json.JSONDecodeError:
            return None

        except Exception as e:
            if "429" in str(e):
                if attempt < MAX_RETRIES - 1:
                    print(f"Rate limited (429), retrying after 35s...")
                    time.sleep(35)
                    continue
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                if attempt < MAX_RETRIES - 1:
                    wait_time = BASE_WAIT_TIME * (2 ** attempt)
                    time.sleep(wait_time)
                    continue
            print(f"Gemini call failed: {str(e)[:200]}")
            return None

    return None


def generate_evaluation_prompt(row, client):
    creator = str(row.get("Creator", "unknown")).capitalize()
    audience = str(row.get("Audience", "unknown")).capitalize()
    source_data = extract_source_data_from_row(row)
    has_source_data = "Yes" if source_data else "No"
    creator_preferences = json.dumps(get_creator_profile(row.get("Creator", "unknown"), row.get("Creator Type")))

    prompt = RUBRIC_GENERATION_PROMPT.replace("{{creator_type}}", creator)
    prompt = prompt.replace("{{audience_type}}", audience)
    prompt = prompt.replace("{{has_source_data}}", has_source_data)
    prompt = prompt.replace("{{creator_preferences}}", creator_preferences)
    generated_prompt = call_gemini(prompt, client)
    return generated_prompt


def evaluate_story_with_generated_prompt(row, generated_prompt, client):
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
    
    return call_gemini_json(complete_prompt, client)


def print_model_scores(label, result):
    if not result or "error" in result:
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
        return scores
    else:
        print(f"  ERROR: Could not parse scores")
        return None
    
def main():
    if not API_KEY:
        print("ERROR: Add your OpenRouter API key to OPENROUTER_API_KEY in config.py")
        return

    client = OpenAI(api_key=API_KEY, base_url="https://openrouter.ai/api/v1")
    
    print(f"\n{'='*100}")
    print(f"JURY EVALUATION - TWO STAGE PROCESS")
    print(f"Stage 1: Generate Complete Evaluation Prompt/Rubrics")
    print(f"Stage 2: Use Generated Prompt to Evaluate Story")
    print(f"{'='*100}\n")
    
    try:
        df = pd.read_excel(EXCEL_FILE_PATH, sheet_name=SHEET_NAME)
    except Exception as e:
        print(f"ERROR reading Excel: {str(e)}")
        return
    
    print(f"Loaded {len(df)} records\n")
    print(f"{'='*100}\n")
    
    all_results = []
    
    for idx, (_, row) in enumerate(df.iterrows(), 1):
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
        
        print(f"\n[STAGE 1] Generating Complete Evaluation Prompt...")
        generated_prompt = generate_evaluation_prompt(row, client)
        
        if generated_prompt:
            print(f"Evaluation prompt generated successfully")
            print(f"Prompt length: {len(generated_prompt)} chars")
        else:
            print(f"Failed to generate evaluation prompt")
            print(f"\n{'='*100}\n")
            continue
        
        time.sleep(2)
        print(f"\n[STAGE 2] Evaluating Story using Generated Prompt...")
        result = evaluate_story_with_generated_prompt(row, generated_prompt, client)
        print_model_scores("Evaluation", result)
        
        print(f"\n{'='*100}\n")
        
        all_results.append({
            "question_num": idx,
            "id": record_id,
            "question": question,
            "source_data_chars": len(source_data) if source_data else 0,
            "creator_type": str(row.get("Creator", "unknown")).capitalize(),
            "audience_type": str(row.get("Audience", "unknown")).capitalize(),
            "generated_evaluation_prompt": generated_prompt,
            "evaluation_result": result
        })
    output = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "process": "Two-Stage (Generate Prompt → Evaluate)",
        "results": all_results
    }
    
    with open("results_prompt3_withgemininew.json", 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to: results_prompt3_withgemininew.json\n")


if __name__ == "__main__":
    main()