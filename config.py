import os

EXCEL_FILE_PATH = r"H:\Documents\Master_Thesis\Work\Master_thesis _code\personafinqa_matched_ground_truth.xlsx"
SHEET_NAME = "Sheet1"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash-lite"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-120b"

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# Same underlying models as GEMINI_MODEL / GROQ_MODEL above, but addressed through
# OpenRouter (using OPENROUTER_API_KEY) instead of calling Google/Groq directly.
OPENROUTER_GEMINI_MODEL = "google/gemini-2.5-flash-lite"
OPENROUTER_GROQ_MODEL = "openai/gpt-oss-120b"

JURY_MODELS = {
    "model_1": {
        # No paid tier exists for nemotron-3-nano-omni-30b-a3b-reasoning (only :free).
        # Closest paid sibling on OpenRouter: nemotron-3-nano-30b-a3b ($0.05/$0.20 per M tokens).
        "name": "nvidia/nemotron-3-nano-30b-a3b",
        "display": "Nemotron 3 Nano",
        "provider": "NVIDIA",
    },
    "model_2": {
        "name": "minimax/minimax-m3",
        "display": "MiniMax M3",
        "provider": "MiniMax",
    },
    "model_3": {
        "name": "nvidia/nemotron-3-super-120b-a12b",
        "display": "Nemotron 3 Super",
        "provider": "NVIDIA",
    },
}

MAX_RETRIES = 5
BASE_WAIT_TIME = 2
RATE_LIMIT_WAIT = 30

# Real per-creator voice preferences for Dimension 4 (creator_voice_alignment).
# Each preference's "expected" is "present" (the behavior should appear) or
# "absent" (the behavior is forbidden). "salience" of "core" weighs more in
# the gate (see PROMPT_TEMPLATE's Dimension 4 aggregation rule).
CREATOR_PREFERENCE_PROFILES = {
    "auditor": [
        {"id": "vm_no_first_person", "salience": "core", "expected": "absent",
         "description": "Auditor voice avoids first-person language ('I', 'we'); writes in a neutral, third-person register."},
        {"id": "vm_no_speculation", "salience": "core", "expected": "absent",
         "description": "Auditor voice states only what the source data verifies; no forward-looking or speculative claims."},
        {"id": "vm_source_attribution", "salience": "standard", "expected": "present",
         "description": "Auditor voice explicitly cites the reporting period/source (e.g., 'per the fiscal 2009 filing')."},
        {"id": "vm_implication_step", "salience": "standard", "expected": "absent",
         "description": "Auditor voice reports facts without drawing business implications or recommendations — that is outside an auditor's remit."},
        {"id": "vm_exact_values", "salience": "core", "expected": "present",
         "description": "Auditor voice cites exact reported figures rather than vague qualifiers ('significant', 'a lot')."},
    ],
    "investment advisor": [
        {"id": "vm_no_first_person", "salience": "core", "expected": "absent",
         "description": "Advisor voice stays professional/third-person even when offering a view; avoids 'I think'."},
        {"id": "vm_no_speculation", "salience": "standard", "expected": "present",
         "description": "Advisor voice is expected to offer a forward-looking read grounded in the data (this is the advisor's job) — but must not go beyond what the data supports."},
        {"id": "vm_source_attribution", "salience": "standard", "expected": "present",
         "description": "Advisor voice cites the reporting period/source when making a claim, to ground the recommendation in fact."},
        {"id": "vm_implication_step", "salience": "core", "expected": "present",
         "description": "Advisor voice is expected to translate the numbers into a concrete implication for the reader/investor (unlike a pure auditor report)."},
        {"id": "vm_exact_values", "salience": "core", "expected": "present",
         "description": "Advisor voice cites exact figures to support any recommendation or implication."},
    ],
}

DEFAULT_CREATOR_PREFERENCES = [
    {"id": "vm_no_first_person", "salience": "core", "expected": "absent",
     "description": "Writes in a neutral, third-person register; avoids 'I'/'we'."},
    {"id": "vm_no_speculation", "salience": "core", "expected": "absent",
     "description": "States only what the source data verifies; no unsupported forward-looking claims."},
    {"id": "vm_source_attribution", "salience": "standard", "expected": "present",
     "description": "Explicitly cites the reporting period/source."},
    {"id": "vm_implication_step", "salience": "standard", "expected": "absent",
     "description": "Reports facts without drawing business implications or recommendations."},
    {"id": "vm_exact_values", "salience": "core", "expected": "present",
     "description": "Cites exact reported figures rather than vague qualifiers."},
]


def get_creator_profile(creator, creator_type=None):
    """Real per-creator voice-preference profile for Dimension 4, keyed by the
    Excel 'Creator' column value (case-insensitive). Falls back to a generic
    profile for any creator not explicitly modeled above."""
    key = str(creator).strip().lower()
    preferences = CREATOR_PREFERENCE_PROFILES.get(key, DEFAULT_CREATOR_PREFERENCES)
    return {
        "creator": str(creator),
        "creator_type": str(creator_type) if creator_type is not None else None,
        "preferences": preferences,
    }
