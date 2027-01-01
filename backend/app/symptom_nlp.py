
from functools import lru_cache

import re
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# SEMANTIC SYMPTOM MATCHING CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.35

MAX_RESULTS = 3


# ============================================================
# FAULT CATEGORY SYMPTOM REFERENCES
# ============================================================

FAULT_SYMPTOM_REFERENCES = {

    "Braking system": [
        "The brake pedal feels soft or spongy when pressed.",
        "The brake pedal sinks unusually far towards the floor.",
        "The vehicle takes longer than usual to stop when braking.",
        "There is a grinding or squealing noise when applying the brakes.",
        "The steering wheel or vehicle vibrates when braking.",
        "The brakes feel weak or less effective than usual.",
        "There is a warning light indicating a problem with the brakes.",
    ],

    "Engine": [
        "The engine shakes or vibrates excessively while running.",
        "The engine struggles to accelerate or produces less power.",
        "The engine misfires or runs unevenly.",
        "The engine idles roughly when the vehicle is stationary.",
        "The engine stalls unexpectedly while running.",
        "The engine makes an unusual knocking or rattling noise.",
        "The engine is difficult to start.",
    ],

    "Electrical system": [
        "The headlights or interior lights flicker unexpectedly.",
        "The vehicle battery repeatedly goes flat.",
        "Electrical components stop working intermittently.",
        "The dashboard displays unusual electrical warning lights.",
        "The vehicle has problems starting because of an electrical issue.",
        "The battery does not appear to charge properly.",
    ],

    "Suspension": [
        "The vehicle bounces excessively after driving over bumps.",
        "The ride feels unusually rough or uncomfortable.",
        "There is a knocking noise when driving over uneven roads.",
        "The vehicle continues bouncing after going over a bump.",
        "The vehicle leans excessively to one side.",
        "There is a clunking noise coming from underneath the vehicle.",
    ],

    "Steering": [
        "The steering wheel feels unusually stiff or heavy.",
        "It is difficult to turn the steering wheel.",
        "The vehicle pulls towards one side while driving.",
        "The steering wheel feels loose or unresponsive.",
        "The steering wheel vibrates or shakes while driving.",
        "The vehicle does not respond properly when turning the steering wheel.",
    ],

    "Tyres and wheels": [
        "One or more tyres repeatedly lose air pressure.",
        "A tyre is flat or has been punctured.",
        "The tyres are wearing unevenly across their surface.",
        "There is visible damage to one of the tyres.",
        "The vehicle vibrates because of a wheel or tyre problem.",
        "The tyre pressure warning light keeps appearing.",
    ],

    "Cooling system": [
        "The engine temperature rises higher than normal.",
        "The temperature gauge keeps climbing while driving.",
        "The engine overheats during normal driving.",
        "Coolant is leaking from underneath the vehicle.",
        "The coolant level keeps dropping.",
        "A warning light indicates a problem with engine temperature.",
        "The radiator appears to be leaking.",
    ],

    "Exhaust system": [
        "The exhaust is making an unusually loud noise.",
        "Thick smoke is coming from the exhaust.",
        "There is a strong smell of exhaust fumes inside the vehicle.",
        "The exhaust system appears to be leaking.",
        "The exhaust produces an unusual amount of smoke when accelerating.",
        "There is an unusual burning smell coming from the vehicle.",
    ],

    "Transmission": [
        "The gears slip while the vehicle is driving.",
        "The vehicle unexpectedly jumps out of gear.",
        "Changing gears feels rough or jerky.",
        "It is difficult to select or change gears.",
        "The gearbox makes unusual noises.",
        "The clutch slips when accelerating.",
        "The clutch pedal feels unusual when pressed.",
    ],
}


# ============================================================
# MODEL LOADING
# ============================================================

@lru_cache(maxsize=1)
def load_sentence_model() -> SentenceTransformer:
    """
    Load the pretrained sentence embedding model once.
    """

    return SentenceTransformer(MODEL_NAME)


# ============================================================
# REFERENCE EMBEDDINGS
# ============================================================

@lru_cache(maxsize=1)
def load_fault_category_embeddings():
    """
    Generate and cache embeddings for all individual
    symptom reference descriptions.
    """

    model = load_sentence_model()

    categories = []
    reference_descriptions = []

    for category, descriptions in FAULT_SYMPTOM_REFERENCES.items():

        for description in descriptions:

            categories.append(category)
            reference_descriptions.append(description)

    embeddings = model.encode(
        reference_descriptions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return categories, reference_descriptions, embeddings


# ============================================================
# SYMPTOM ASSERTION AND NEGATION HANDLING
# ============================================================


NEGATED_SYMPTOM_PATTERN = re.compile(
    r"\b(?:"
    r"no|"
    r"not|"
    r"never|"
    r"without|"
    r"doesn't|"
    r"doesnt|"
    r"isn't|"
    r"isnt|"
    r"aren't|"
    r"arent|"
    r"wasn't|"
    r"wasnt|"
    r"weren't|"
    r"werent|"
    r"haven't|"
    r"havent|"
    r"hasn't|"
    r"hasnt|"
    r"don't|"
    r"dont|"
    r"didn't|"
    r"didnt"
    r")\b",
    re.IGNORECASE,
)


NEGATIVE_ACTION_FAULT_PATTERN = re.compile(
    r"\b(?:"
    r"doesn't start|"
    r"doesnt start|"
    r"does not start|"
    r"won't start|"
    r"will not start|"
    r"cannot start|"
    r"can't start|"
    r"cant start|"
    r"fails to start|"
    r"refuses to start|"
    r"doesn't accelerate|"
    r"doesnt accelerate|"
    r"does not accelerate|"
    r"won't accelerate|"
    r"will not accelerate|"
    r"cannot accelerate|"
    r"can't accelerate|"
    r"cant accelerate|"
    r"fails to accelerate|"
    r"doesn't respond|"
    r"doesnt respond|"
    r"does not respond|"
    r"won't respond|"
    r"will not respond|"
    r"cannot respond|"
    r"can't respond|"
    r"cant respond"
    r")\b",
    re.IGNORECASE,
)


VAGUE_DESCRIPTION_PATTERN = re.compile(
    r"^(?:the\s+)?(?:car|vehicle)\s+"
    r"(?:feels|seems|is)\s+"
    r"(?:unusual|strange|different|weird|off)"
    r"(?:\s+to\s+drive)?$",
    re.IGNORECASE,
)


NORMAL_CONDITION_PATTERN = re.compile(
    r"\b(?:"
    r"everything seems normal|"
    r"everything is normal|"
    r"everything feels normal|"
    r"nothing seems wrong|"
    r"nothing is wrong|"
    r"no problems|"
    r"no issues|"
    r"working normally|"
    r"works normally|"
    r"operating normally|"
    r"the brakes are fine|"
    r"the engine is fine|"
    r"the steering is fine|"
    r"the tyres are fine"
    r")\b",
    re.IGNORECASE,
)



def extract_asserted_symptom_clauses(
    description: str,
) -> list[str]:
    """
    Split a description into individual clauses and exclude
    clauses that explicitly negate a symptom or describe
    a normal vehicle condition.

    Negative actions that indicate operational faults are
    retained for semantic analysis.
    """

    clauses = re.split(
        r"\b(?:but|however|although|whereas)\b"
        r"|\band(?=\s+(?:the|a|an|my|your|one|both|brake|brakes|engine|"
        r"tyre|tyres|wheel|wheels|steering|suspension|gearbox|clutch|"
        r"battery|lights|exhaust|coolant|radiator|temperature|there)\b)"
        r"|[,;.!?]",
        description,
        flags=re.IGNORECASE,
    )

    asserted_clauses = []

    for clause in clauses:

        clause = clause.strip()

        if not clause:
            continue

        if VAGUE_DESCRIPTION_PATTERN.fullmatch(clause):
            continue

        if NORMAL_CONDITION_PATTERN.search(clause):
            continue

        # Retain negative actions that describe faults.
        if NEGATIVE_ACTION_FAULT_PATTERN.search(clause):
            asserted_clauses.append(clause)
            continue

        # Exclude clauses that explicitly negate symptoms.
        if NEGATED_SYMPTOM_PATTERN.search(clause):
            continue

        asserted_clauses.append(clause)

    return asserted_clauses


# ============================================================
# SEMANTIC SYMPTOM MATCHING
# ============================================================



def match_vehicle_symptoms_semantically(
    description: str,
    timing: str,
) -> list[dict]:
    """
    Match each asserted symptom clause to its strongest
    semantic fault category.

    Multiple clauses may produce different categories.
    Duplicate categories are consolidated using their
    strongest individual clause match.

    Similarity scores are not diagnostic probabilities.
    """

    symptom_clauses = extract_asserted_symptom_clauses(
        description
    )

    if not symptom_clauses:
        return []

    model = load_sentence_model()

    (
        categories,
        reference_descriptions,
        reference_embeddings,
    ) = load_fault_category_embeddings()

    symptom_descriptions = [
        f"{clause}. This occurs: {timing.strip()}."
        for clause in symptom_clauses
    ]

    symptom_embeddings = model.encode(
        symptom_descriptions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    similarity_matrix = np.dot(
        symptom_embeddings,
        reference_embeddings.T,
    )

    # Store the strongest reference for each category.
    category_matches = {}

    # Match each symptom clause independently.
    for symptom_index, symptom_clause in enumerate(
        symptom_clauses
    ):

        clause_category_scores = {}

        for reference_index, category in enumerate(categories):

            score = float(
                similarity_matrix[
                    symptom_index,
                    reference_index,
                ]
            )

            current_match = clause_category_scores.get(category)

            if (
                current_match is None
                or score > current_match["similarity_score"]
            ):
                clause_category_scores[category] = {
                    "similarity_score": score,
                    "matched_reference": reference_descriptions[
                        reference_index
                    ],
                }

        if not clause_category_scores:
            continue

        # Select the strongest category for this clause.
        best_category = max(
            clause_category_scores,
            key=lambda category: (
                clause_category_scores[category][
                    "similarity_score"
                ]
            ),
        )

        best_match = clause_category_scores[best_category]

        if best_match["similarity_score"] < SIMILARITY_THRESHOLD:
            continue

        # Consolidate repeated categories across clauses.
        existing_match = category_matches.get(best_category)

        if (
            existing_match is None
            or best_match["similarity_score"]
            > existing_match["similarity_score"]
        ):
            category_matches[best_category] = {
                "fault_category": best_category,
                "similarity_score": best_match[
                    "similarity_score"
                ],
                "matched_reference": best_match[
                    "matched_reference"
                ],
                "matched_symptom": symptom_clause,
            }

    ranked_matches = sorted(
        category_matches.values(),
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    return [
        {
            "fault_category": result["fault_category"],
            "similarity_score": round(
                result["similarity_score"],
                4,
            ),
            "matched_reference": result["matched_reference"],
            "matched_symptom": result["matched_symptom"],
            "matching_method": "semantic_similarity",
        }
        for result in ranked_matches[:MAX_RESULTS]
    ]
