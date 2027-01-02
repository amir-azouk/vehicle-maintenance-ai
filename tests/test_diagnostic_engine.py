import numpy as np
from app.services.diagnostic_engine import (
    get_faults_for_categories,
    get_components_for_faults,
    load_knowledge_base,
    rank_faults_by_symptoms,
)


def test_load_knowledge_base_returns_faults_and_components():
    faults, components = load_knowledge_base()

    assert faults
    assert components
    assert "BRK-001" in faults
    assert "CMP-BRK-001" in components


def test_get_faults_for_braking_category():
    faults = get_faults_for_categories([
        {"fault_category": "Braking system"}
    ])

    assert faults
    assert all(
        fault["system"] == "Braking system"
        for fault in faults
    )


def test_get_faults_filters_by_powertrain():
    faults = get_faults_for_categories(
        [{"fault_category": "Braking system"}],
        powertrain_type="petrol",
    )

    assert faults
    assert all(
        "petrol" in [
            powertrain.casefold()
            for powertrain in fault["powertrain_types"]
        ]
        for fault in faults
    )


def test_get_faults_returns_empty_for_unknown_category():
    faults = get_faults_for_categories([
        {"fault_category": "Unknown system"}
    ])

    assert faults == []


def test_get_components_for_faults_returns_unique_components():
    faults, _ = load_knowledge_base()

    matching_faults = [
        faults["BRK-001"],
        faults["BRK-002"],
    ]

    components = get_components_for_faults(matching_faults)
    component_ids = [
        component["component_id"]
        for component in components
    ]

    assert component_ids
    assert len(component_ids) == len(set(component_ids))
    assert "CMP-BRK-001" in component_ids

    import numpy as np
from unittest.mock import patch


class MockSentenceModel:
    def encode(
        self,
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        embeddings = {
            "The brakes squeal when slowing down. This occurs: While braking.": [1.0, 0.0],
            "There is a grinding noise during braking. This occurs: While braking.": [0.9, 0.1],
            "Squealing or squeaking when braking": [1.0, 0.0],
            "Grinding noise during braking": [0.9, 0.1],
            "Brake pedal feels soft": [0.0, 1.0],
        }

        return np.array([
            embeddings.get(
                sentence,
                embeddings.get(
                    sentence[0].upper() + sentence[1:],
                    [0.0, 0.0],
                ),
            )
            for sentence in sentences
        ])


def test_rank_faults_by_symptoms_ranks_matching_fault_first():
    faults, _ = load_knowledge_base()

    candidate_faults = [
        faults["BRK-001"],
        faults["BRK-002"],
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=MockSentenceModel(),
    ):
        results = rank_faults_by_symptoms(
            description=(
                "The brakes squeal when slowing down, "
                "and there is a grinding noise during braking."
            ),
            timing="While braking",
            candidate_faults=candidate_faults,
        )

    assert results
    assert results[0]["fault_id"] == "BRK-001"
    assert results[0]["similarity_score"] > 0
    assert results[0]["matched_symptoms"]


def test_rank_faults_returns_empty_without_candidates():
    results = rank_faults_by_symptoms(
        description="The brakes squeal when slowing down.",
        timing="While braking",
        candidate_faults=[],
    )

    assert results == []


def test_rank_faults_returns_empty_without_asserted_symptoms():
    faults, _ = load_knowledge_base()

    results = rank_faults_by_symptoms(
        description="The brakes are fine and working normally.",
        timing="While braking",
        candidate_faults=[faults["BRK-001"]],
    )

    assert results == []


def test_rank_faults_returns_structured_evidence():
    faults, _ = load_knowledge_base()

    candidate_faults = [
        faults["BRK-001"],
    ]

    class EvidenceMockModel:
        def encode(
            self,
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ):
            embeddings = []

            for sentence in sentences:
                if "brakes squeal" in sentence.casefold():
                    embeddings.append([1.0, 0.0])
                elif "squealing or squeaking" in sentence.casefold():
                    embeddings.append([1.0, 0.0])
                else:
                    embeddings.append([0.0, 1.0])

            return np.array(embeddings)

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=EvidenceMockModel(),
    ):
        results = rank_faults_by_symptoms(
            description="The brakes squeal when slowing down.",
            timing="While braking",
            candidate_faults=candidate_faults,
        )

    assert results

    result = results[0]

    assert result["fault_id"] == "BRK-001"
    assert "matched_evidence" in result
    assert result["matched_evidence"]

    matched = result["matched_evidence"][0]

    assert matched["relationship"] == "associated"
    assert matched["evidence_id"] == "BRK-001-E02"
    assert matched["explanation"]
    assert matched["source_ids"]
