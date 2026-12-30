
from functools import lru_cache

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
# SEMANTIC SYMPTOM MATCHING
# ============================================================

def match_vehicle_symptoms_semantically(
    description: str,
    timing: str,
) -> list[dict]:
    """
    Compare a driver's symptom description against individual
    symptom references using sentence embeddings.

    The strongest reference match is retained for each
    fault category.

    Similarity scores are not diagnostic probabilities.
    """

    combined_description = (
        f"{description.strip()}. "
        f"When it occurs: {timing.strip()}."
    )

    model = load_sentence_model()

    (
        categories,
        reference_descriptions,
        reference_embeddings,
    ) = load_fault_category_embeddings()

    symptom_embedding = model.encode(
        [combined_description],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    # Calculate cosine similarity against every reference.
    similarity_scores = np.dot(
        reference_embeddings,
        symptom_embedding,
    )

    # Keep the strongest reference match for each category.
    category_matches = {}

    for index, category in enumerate(categories):

        score = float(similarity_scores[index])

        if (
            category not in category_matches
            or score > category_matches[category]["similarity_score"]
        ):

            category_matches[category] = {
                "fault_category": category,
                "similarity_score": score,
                "matched_reference": reference_descriptions[index],
            }

    # Rank categories by their strongest reference match.
    ranked_matches = sorted(
        category_matches.values(),
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    matches = []

    for result in ranked_matches[:MAX_RESULTS]:

        if result["similarity_score"] < SIMILARITY_THRESHOLD:
            continue

        matches.append({
            "fault_category": result["fault_category"],
            "similarity_score": round(
                result["similarity_score"],
                4,
            ),
            "matched_reference": result["matched_reference"],
            "matching_method": "semantic_similarity",
        })

    return matches
