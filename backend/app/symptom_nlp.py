
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# SEMANTIC SYMPTOM MATCHING CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Initial experimental threshold.
# This must be evaluated and adjusted using test examples.
SIMILARITY_THRESHOLD = 0.35

MAX_RESULTS = 3


# ============================================================
# FAULT CATEGORY REFERENCE DESCRIPTIONS
# ============================================================

FAULT_CATEGORY_DESCRIPTIONS = {
    "Braking system": (
        "Problems with the vehicle's braking system. "
        "Symptoms include a brake pedal that feels soft, spongy "
        "or sinks towards the floor, reduced braking performance, "
        "longer stopping distances, grinding or squealing noises "
        "when applying the brakes, vibration during braking, "
        "brake fluid leaks and brake warning indicators."
    ),

    "Engine": (
        "Problems affecting engine operation and performance. "
        "Symptoms include difficulty starting the engine, rough "
        "idling, engine misfires, knocking or unusual engine noises, "
        "engine shaking, stalling, loss of power, poor acceleration "
        "and unusual engine behaviour while driving."
    ),

    "Electrical system": (
        "Problems with the vehicle's electrical system, battery "
        "or charging system. Symptoms include flickering lights, "
        "electrical components failing, dashboard warning lights, "
        "repeated battery discharge, starting problems caused by "
        "electrical issues and charging system warnings."
    ),

    "Suspension": (
        "Problems affecting the vehicle's suspension and ride "
        "quality. Symptoms include excessive bouncing, a rough or "
        "uneven ride, knocking or clunking over bumps, unusual "
        "suspension noises, excessive body movement and the vehicle "
        "leaning to one side."
    ),

    "Steering": (
        "Problems affecting steering operation and control. "
        "Symptoms include a steering wheel that feels unusually "
        "heavy or stiff, difficulty turning, loose or unresponsive "
        "steering, the vehicle pulling to one side and vibration "
        "or shaking through the steering wheel."
    ),

    "Tyres and wheels": (
        "Problems involving tyres, wheels and wheel condition. "
        "Symptoms include repeated loss of tyre pressure, flat or "
        "punctured tyres, uneven tyre wear, damaged tyres, vibration "
        "through the vehicle caused by the wheels and problems "
        "associated with wheel balancing."
    ),

    "Cooling system": (
        "Problems with engine cooling and temperature regulation. "
        "Symptoms include the engine overheating, the temperature "
        "gauge rising unusually high, coolant leaks, falling coolant "
        "levels, radiator problems and engine temperature warnings."
    ),

    "Exhaust system": (
        "Problems affecting the vehicle's exhaust system. Symptoms "
        "include unusually loud exhaust noise, exhaust leaks, "
        "excessive smoke, unusual exhaust fumes, fumes entering "
        "the vehicle cabin and unusual smells coming from the exhaust."
    ),

    "Transmission": (
        "Problems involving the gearbox, transmission or clutch. "
        "Symptoms include difficulty selecting or changing gears, "
        "gears slipping, the vehicle jumping out of gear, rough or "
        "jerky gear changes, unusual gearbox noises and clutch "
        "slipping or unusual clutch pedal behaviour."
    ),
}


# ============================================================
# MODEL LOADING
# ============================================================

@lru_cache(maxsize=1)
def load_sentence_model() -> SentenceTransformer:
    """
    Load the pretrained sentence embedding model once.

    The cached model is reused for subsequent symptom
    analysis requests.
    """

    return SentenceTransformer(MODEL_NAME)


# ============================================================
# REFERENCE EMBEDDINGS
# ============================================================

@lru_cache(maxsize=1)
def load_fault_category_embeddings():
    """
    Generate and cache an embedding for each fault
    category reference description.
    """

    model = load_sentence_model()

    categories = list(FAULT_CATEGORY_DESCRIPTIONS.keys())

    descriptions = [
        FAULT_CATEGORY_DESCRIPTIONS[category]
        for category in categories
    ]

    embeddings = model.encode(
        descriptions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return categories, embeddings


# ============================================================
# SEMANTIC SYMPTOM MATCHING
# ============================================================

def match_vehicle_symptoms_semantically(
    description: str,
    timing: str,
) -> list[dict]:
    """
    Compare a driver's symptom description with fault
    category reference descriptions using sentence embeddings.

    Similarity scores indicate semantic similarity only.
    They are not probabilities of mechanical faults.
    """

    combined_description = (
        f"{description.strip()}. "
        f"When it occurs: {timing.strip()}."
    )

    model = load_sentence_model()

    categories, category_embeddings = (
        load_fault_category_embeddings()
    )

    symptom_embedding = model.encode(
        [combined_description],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    # Calculate cosine similarity between the symptom and
    # each fault category reference embedding.
    similarity_scores = np.dot(
        category_embeddings,
        symptom_embedding,
    )

    ranked_indices = np.argsort(similarity_scores)[::-1]

    matches = []

    for index in ranked_indices[:MAX_RESULTS]:

        similarity_score = float(similarity_scores[index])

        if similarity_score < SIMILARITY_THRESHOLD:
            continue

        matches.append({
            "fault_category": categories[index],
            "similarity_score": round(
                similarity_score,
                4,
            ),
            "matching_method": "semantic_similarity",
        })

    return matches
