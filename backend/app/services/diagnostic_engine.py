import json
import numpy as np

from app.symptom_nlp import load_sentence_model
from app.symptom_nlp import extract_asserted_symptom_clauses
from functools import lru_cache
from pathlib import Path


KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


@lru_cache(maxsize=1)
def load_knowledge_base() -> tuple[dict, dict]:
    """
    Load fault and component records from the structured knowledge base.
    """

    faults_path = KNOWLEDGE_BASE_DIR / "faults.json"
    components_path = KNOWLEDGE_BASE_DIR / "components.json"

    with faults_path.open("r", encoding="utf-8") as file:
        faults_data = json.load(file)

    with components_path.open("r", encoding="utf-8") as file:
        components_data = json.load(file)

    faults = {
        fault["fault_id"]: fault
        for fault in faults_data["faults"]
    }

    components = {
        component["component_id"]: component
        for component in components_data["components"]
    }

    return faults, components

def get_faults_for_categories(
    category_matches: list[dict],
    powertrain_type: str | None = None,
) -> list[dict]:
    """
    Retrieve structured fault records belonging to the identified
    semantic categories.
    """

    faults, _ = load_knowledge_base()

    categories = {
        match["fault_category"].casefold()
        for match in category_matches
        if match.get("fault_category")
    }

    matching_faults = []

    for fault in faults.values():
        if fault["system"].casefold() not in categories:
            continue

        if (
            powertrain_type
            and powertrain_type.casefold()
            not in [item.casefold() for item in fault["powertrain_types"]]
        ):
            continue

        matching_faults.append(fault)

    return matching_faults
def get_components_for_faults(
    matching_faults: list[dict],
) -> list[dict]:
    """
    Retrieve unique component records associated with matching faults.
    """

    _, components = load_knowledge_base()

    component_ids = {
        component_id
        for fault in matching_faults
        for component_id in fault.get("component_ids", [])
    }

    matching_components = [
        components[component_id]
        for component_id in component_ids
        if component_id in components
    ]

    return matching_components


def rank_faults_by_symptoms(
    description: str,
    timing: str,
    candidate_faults: list[dict],
) -> list[dict]:
    """
    Rank candidate faults using semantic evidence from reported symptoms.

    All symptom evidence is retained for transparency.
    Similarity scores represent semantic similarity, not fault probability.
    """

    symptom_clauses = extract_asserted_symptom_clauses(description)

    if not symptom_clauses or not candidate_faults:
        return []

    model = load_sentence_model()

    reported_symptoms = [
        f"{clause}. This occurs: {timing.strip()}."
        for clause in symptom_clauses
    ]

    reference_pairs = [
        (fault, symptom)
        for fault in candidate_faults
        for symptom in fault.get("symptoms", [])
    ]

    if not reference_pairs:
        return []

    reference_descriptions = [
        symptom for _, symptom in reference_pairs
    ]

    reported_embeddings = model.encode(
        reported_symptoms,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    reference_embeddings = model.encode(
        reference_descriptions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    similarity_matrix = np.dot(
        reported_embeddings,
        reference_embeddings.T,
    )

    ranked_faults = []

    for fault in candidate_faults:
        fault_reference_indices = [
            index
            for index, (reference_fault, _) in enumerate(reference_pairs)
            if reference_fault["fault_id"] == fault["fault_id"]
        ]

        if not fault_reference_indices:
            continue

        symptom_evidence = []

        for symptom_index, reported_symptom in enumerate(symptom_clauses):
            best_reference_index = max(
                fault_reference_indices,
                key=lambda index: similarity_matrix[
                    symptom_index, index
                ],
            )

            score = float(
                similarity_matrix[
                    symptom_index, best_reference_index
                ]
            )

            symptom_evidence.append({
                "reported_symptom": reported_symptom,
                "matching_reference": reference_descriptions[
                    best_reference_index
                ],
                "similarity_score": round(score, 4),
                "meets_exploratory_threshold": score >= 0.55,
            })

        symptom_evidence.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        strongest_evidence = symptom_evidence[:2]

        ranking_score = sum(
            item["similarity_score"]
            for item in strongest_evidence
        ) / len(strongest_evidence)

        ranked_faults.append({
            "fault_id": fault["fault_id"],
            "fault_name": fault["name"],
            "similarity_score": round(ranking_score, 4),

            # Retain every reported symptom and its strongest reference match.
            "matched_symptoms": symptom_evidence,

            # Preserve the two strongest matches used for ranking.
            "strongest_matched_symptoms": strongest_evidence,

            "supporting_symptom_count": sum(
                item["meets_exploratory_threshold"]
                for item in symptom_evidence
            ),

            "diagnostic_checks": fault.get("diagnostic_checks", []),
            "possible_causes": fault.get("possible_causes", []),

            "matching_method": "multi_symptom_semantic_similarity",
        })

    ranked_faults.sort(
        key=lambda item: (
            item["similarity_score"],
            item["supporting_symptom_count"],
        ),
        reverse=True,
    )

    return ranked_faults
