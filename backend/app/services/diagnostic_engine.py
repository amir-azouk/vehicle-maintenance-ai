import json
import numpy as np

from app.symptom_nlp import load_sentence_model
from app.symptom_nlp import extract_asserted_symptom_clauses
from functools import lru_cache
from pathlib import Path


KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"

MIN_EVIDENCE_SIMILARITY = 0.45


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
    Rank candidate faults using structured symptom evidence where available.

    Relationship weights are experimental ranking heuristics.
    Similarity scores are not diagnostic probabilities.
    """

    symptom_clauses = extract_asserted_symptom_clauses(description)

    if not symptom_clauses or not candidate_faults:
        return []

    model = load_sentence_model()

    reported_symptoms = [
        f"{clause}. This occurs: {timing.strip()}."
        for clause in symptom_clauses
    ]

    reference_pairs = []

    for fault in candidate_faults:
        structured_evidence = fault.get("symptom_evidence", [])

        if structured_evidence:
            for evidence in structured_evidence:
                reference_pairs.append({
                    "fault_id": fault["fault_id"],
                    "symptom": evidence["symptom"],
                    "evidence": evidence,
                    "relationship": evidence["relationship"],
                })
        else:
            # Preserve compatibility with fault records that do not
            # yet contain structured symptom evidence.
            for symptom in fault.get("symptoms", []):
                reference_pairs.append({
                    "fault_id": fault["fault_id"],
                    "symptom": symptom,
                    "evidence": None,
                    "relationship": "unclassified",
                })

    if not reference_pairs:
        return []

    reference_descriptions = [
        pair["symptom"] for pair in reference_pairs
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

    relationship_weights = {
        "direct": 1.0,
        "associated": 0.65,
        "nonspecific": 0.25,
        "unclassified": 0.65,
    }

    ranked_faults = []

    for fault in candidate_faults:
        fault_id = fault["fault_id"]

        fault_reference_indices = [
            index
            for index, pair in enumerate(reference_pairs)
            if pair["fault_id"] == fault_id
        ]

        if not fault_reference_indices:
            continue

        # Find the strongest evidence match for each reported symptom.
        clause_matches = []

        for symptom_index, reported_symptom in enumerate(symptom_clauses):
            best_reference_index = max(
                fault_reference_indices,
                key=lambda index: similarity_matrix[
                    symptom_index, index
                ],
            )

            reference = reference_pairs[best_reference_index]

            similarity_score = float(
                similarity_matrix[
                    symptom_index, best_reference_index
                ]
            )

            # Reject evidence that is not sufficiently similar
            # to the reported symptom.
            if similarity_score < MIN_EVIDENCE_SIMILARITY:
                continue

            relationship = reference["relationship"]
            relationship_weight = relationship_weights[relationship]

            clause_matches.append({
                "reported_symptom": reported_symptom,
                "matching_reference": reference["symptom"],
                "similarity_score": round(similarity_score, 4),
                "relationship": relationship,
                "relationship_weight": relationship_weight,
                "weighted_score": round(
                    similarity_score * relationship_weight,
                    4,
                ),
                "evidence": reference["evidence"],
            })

        # Prevent the same evidence record from being counted more
        # than once across multiple reported symptom clauses.
        unique_matches = {}

        for match in clause_matches:
            evidence = match["evidence"]

            if evidence is None:
                key = (
                    match["reported_symptom"],
                    match["matching_reference"],
                )
            else:
                key = evidence["evidence_id"]

            existing = unique_matches.get(key)

            if (
                existing is None
                or match["weighted_score"] > existing["weighted_score"]
            ):
                unique_matches[key] = match

        unique_matches = list(unique_matches.values())

        unique_matches.sort(
            key=lambda item: item["weighted_score"],
            reverse=True,
        )

        strongest_matches = unique_matches[:2]

        if not strongest_matches:
            continue

        ranking_score = sum(
            item["weighted_score"]
            for item in strongest_matches
        ) / len(strongest_matches)

        matched_evidence = []

        for match in unique_matches:
            evidence = match["evidence"]

            if evidence is None:
                continue

            matched_evidence.append({
                "evidence_id": evidence["evidence_id"],
                "reported_symptom": match["reported_symptom"],
                "matching_reference": match["matching_reference"],
                "relationship": match["relationship"],
                "similarity_score": match["similarity_score"],
                "relationship_weight": match["relationship_weight"],
                "weighted_score": match["weighted_score"],
                "explanation": evidence["explanation"],
                "source_ids": evidence["source_ids"],
                "limitations": evidence.get("limitations", []),
            })

        ranked_faults.append({
            "fault_id": fault_id,
            "fault_name": fault["name"],

            # Weighted ranking score, not a fault probability.
            "ranking_score": round(ranking_score, 4),

            "matched_symptoms": [
                {
                    "reported_symptom": match["reported_symptom"],
                    "matching_reference": match["matching_reference"],
                    "similarity_score": match["similarity_score"],
                    "meets_exploratory_threshold": (
                        match["similarity_score"] >= 0.55
                    ),
                }
                for match in unique_matches
            ],

            "strongest_matched_symptoms": [
                {
                    "reported_symptom": match["reported_symptom"],
                    "matching_reference": match["matching_reference"],
                    "similarity_score": match["similarity_score"],
                }
                for match in strongest_matches
            ],

            "matched_evidence": matched_evidence,

            "supporting_symptom_count": len(unique_matches),

            "diagnostic_checks": fault.get("diagnostic_checks", []),
            "possible_causes": fault.get("possible_causes", []),

            "matching_method": (
                "structured_evidence_semantic_similarity"
                if matched_evidence
                else "legacy_semantic_similarity"
            ),
        })

    ranked_faults.sort(
        key=lambda item: (
            item["ranking_score"],
            item["supporting_symptom_count"],
        ),
        reverse=True,
    )

    return ranked_faults
